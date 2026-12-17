"""Loaders and drawing helpers for 26-12-16.ipynb (second-law interface contours).

Read-only: no solver calls. Contours reuse the 26-10-27 display pipeline
(_iso_plot.contour_arrays: log10 v masked at every non-accepted point, PCHIP
refinement along each ray or row only between consecutive accepted points).
The adiabatic polar payload uses the same transform as the isothermal one,
x = 1 + 4.5 rho cos(theta), T = 120 rho sin(theta), so it is wrapped as a
pseudo-payload and drawn by the same code.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_RUNTIME = ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if "scipy" not in sys.modules and _RUNTIME.is_dir():
    sys.path.insert(0, str(_RUNTIME))   # the venv SciPy wheel does not load on macOS 27
for _path in (ROOT / "new_paper_calculations/26-10-27/isothermal", ROOT / "new_paper_calculations/26-10-26/shared"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import _iso_plot as iso_plot  # noqa: E402
import nonrel_plot  # noqa: E402

PATHS = dict(
    iso_new=HERE / "isothermal",
    iso_old=ROOT / "new_paper_calculations/26-10-27/isothermal",
    adiabatic_new=HERE / "adiabatic/adiabatic-second-law.npy",
    adiabatic_old_base=ROOT / "new_paper_calculations/26-10-24/T0plus0p1-adiabatic-slow.npy",
    adiabatic_old_domain=ROOT / "new_paper_calculations/26-10-24/T0plus0p1-domain.npy",
    adiabatic_old_extension=ROOT / "new_paper_calculations/26-10-26/nonrel-contour-extension.npy",
)


def load(path):
    return np.load(path, allow_pickle=True).item()


def load_iso(panel, version="new"):
    """Isothermal numerical payload: panel 'highT' (polar) or 'lowT' (rows); version 'new' or 'old'."""
    return load(PATHS["iso_" + version] / panel / f"isothermal-{panel}-numerical.npy")


def iso_boundaries(version="new"):
    """{'inner': (x, T), 'outer': (x, T)} from the saved boundary curves, sorted in T."""
    data = np.load(PATHS["iso_" + version] / "highT/boundary-curves.npz")
    curves = {}
    for name in ("inner", "outer"):
        order = np.argsort(data[name + "_T"], kind="stable")
        curves[name] = (np.asarray(data[name + "_x"])[order], np.asarray(data[name + "_T"])[order])
    return curves


def status_counts(payload):
    statuses = np.asarray(payload["status"]).astype(str)
    return {str(s): int(np.sum(statuses == s)) for s in np.unique(statuses)}


def adiabatic_pseudo_payload(payload, field="speed_m_s"):
    """The adiabatic payload as a polar mesh payload for iso_plot.contour_arrays."""
    rows = np.asarray(payload["ray_ids"], dtype=int)   # every ray in production, four in --smoke
    values = np.asarray(payload[field], dtype=float)[rows]
    status = np.asarray(payload["status"]).astype(str)[rows]
    accepted = (status == "accepted") & np.isfinite(values) & (values > 0)
    return dict(mesh=dict(kind="polar", theta=np.asarray(payload["theta"])[rows], fractions=np.asarray(payload["fractions"]),
                          boundaries=payload["edges"]),
                speed_m_s=np.where(accepted, values, np.nan),
                status=np.where(accepted, "accepted", status))


def adiabatic_edge_curves(payload):
    """Dense-ray edge curves {'blue', 'inner', 'outer'} as (x, T), ordered in theta; NaN rays dropped."""
    curves = {}
    for name in ("blue", "inner", "outer"):
        rows = [e for e in payload["dense_edges"] if np.isfinite(e["rho_" + name])
                and not (name == "outer" and e["outer_is_window"])]
        rows.sort(key=lambda e: e["theta"])
        curves[name] = (np.array([e["x_" + name] for e in rows]), np.array([e["T_" + name] for e in rows]))
    return curves


def adiabatic_region_polygons(payload, far=1e3):
    """Closed polygons: 'no_front' (origin to blue edge), 'nm_stable' (blue to inner edge),
    'direct_udd' (beyond the outer edge). The axes clip them to the panel."""
    curves = adiabatic_edge_curves(payload)
    xb, Tb = curves["blue"]
    xi, Ti = curves["inner"]
    xo, To = curves["outer"]
    no_front = np.column_stack([np.r_[1.0, xb, 1.0], np.r_[0.0, Tb, Tb[-1]]])
    nm_stable = np.column_stack([np.r_[xb, xi[::-1]], np.r_[Tb, Ti[::-1]]])
    direct = np.column_stack([np.r_[xo, xo[-1], far, far], np.r_[To, far, far, 0.0]])
    return dict(no_front=no_front, nm_stable=nm_stable, direct_udd=direct), curves


def load_old_adiabatic():
    """Published T(0+) = 0.1 MeV contour data (26-10-24 grid + 26-10-26 extension), as in All_Plots_new cell 17."""
    saved = nonrel_plot.load_contour_data(PATHS["adiabatic_old_base"], PATHS["adiabatic_old_domain"],
                                          PATHS["adiabatic_old_extension"], 0.1)
    inner = nonrel_plot.boundary_curve(saved["boundary"]["gap_curve_records_by_T0plus"][0.1], saved["transform"], 401)
    outer = nonrel_plot.boundary_curve(saved["boundary"]["A_curve_records"], saved["transform"], 401)
    return dict(body=saved["body"], outer_strip=saved["outer"], inner=inner, outer=outer)


def line_set(axis, lines, colors, line_style, line_width, zorder):
    """Draw contour_lines output as a ContourSet (so clabel can label it)."""
    return iso_plot._line_set(axis, lines, dict(zip(lines, colors)), line_style, line_width, zorder)


def label_lines(axis, lines, colors, targets, font_size, font_family=None, box_color="white", box_pad=0.08,
                zorder=6, fmt="%g", log_T=False):
    """One inline-style text label per level, on the longest segment, at the target temperature,
    in the level's color. fmt is a %-format or a {level: text} dict. Levels whose lines do not
    reach the target are skipped."""
    texts = []
    for level, color in zip(lines, colors):
        target = targets.get(float(level))
        if target is None:
            continue
        segments = [s for s in lines[level] if len(s) > 1 and s[:, 1].min() <= target <= s[:, 1].max()]
        if not segments:
            continue
        segment = max(segments, key=len)
        order = np.argsort(segment[:, 1])
        x = float(np.interp(np.log(target) if log_T else target,
                            np.log(segment[order, 1]) if log_T else segment[order, 1], segment[order, 0]))
        label = fmt.get(float(level), "%g" % level) if isinstance(fmt, dict) else fmt % level
        text = axis.text(x, target, label, color=color, fontsize=font_size, ha="center", va="center",
                         zorder=zorder, bbox=dict(boxstyle=f"square,pad={box_pad}", facecolor=box_color,
                                                  edgecolor="none"),
                         **({"fontfamily": font_family} if font_family else {}))
        texts.append(text)
    return texts


def polar_lines(payload, levels, upsample=8):
    """Contour lines of a polar payload (isothermal highT or wrapped adiabatic), linear T."""
    return iso_plot.contour_lines(*iso_plot.contour_arrays(payload, upsample), levels)


def iso_full_lines(low_payload, high_payload, levels, upsample=8, split_temperature=10.0):
    """Row-mesh contours below split_temperature, polar-mesh contours above."""
    return iso_plot.full_temperature_contour_lines(low_payload, high_payload, levels, upsample, split_temperature)


def speed_ratio(new, old):
    """new/old speed where both points are accepted on the same mesh."""
    both = (np.asarray(new["status"]).astype(str) == "accepted") & (np.asarray(old["status"]).astype(str) == "accepted")
    return np.asarray(new["speed_m_s"], float)[both] / np.asarray(old["speed_m_s"], float)[both]


def style_axes(axis, *, x_limits, y_limits, x_ticks, y_ticks, y_tick_labels=None, y_scale="linear",
               x_label, y_label, title, label_font_size, tick_font_size, font_family=None,
               tick_direction="in", tick_length=4, tick_width=0.9, spine_width=0.8, box_aspect=1.0, title_pad=8):
    axis.set(xlim=x_limits, ylim=y_limits, yscale=y_scale)
    axis.set_xticks(x_ticks)
    axis.set_yticks(y_ticks, labels=y_tick_labels)
    axis.set_box_aspect(box_aspect)
    font = {"fontfamily": font_family} if font_family else {}
    axis.set_xlabel(x_label, fontsize=label_font_size, **font)
    axis.set_ylabel(y_label, fontsize=label_font_size, **font)
    axis.set_title(title, fontsize=label_font_size, pad=title_pad, **font)
    axis.tick_params(which="both", direction=tick_direction, top=True, right=True)
    axis.tick_params(which="major", length=tick_length, width=tick_width, labelsize=tick_font_size,
                     **({"labelfontfamily": font_family} if font_family else {}))
    for spine in axis.spines.values():
        spine.set_linewidth(spine_width)


def region_text(axis, position, text, color, font_size, font_family=None, rotation=0, arrow_to=None,
                zorder=6):
    """Region name at position; with arrow_to, an arrow from the text to that point."""
    font = {"fontfamily": font_family} if font_family else {}
    if arrow_to is None:
        return axis.text(*position, text, color=color, fontsize=font_size, ha="center", va="center",
                         rotation=rotation, zorder=zorder, **font)
    return axis.annotate(text, xy=arrow_to, xytext=position, color=color, fontsize=font_size, ha="center",
                         va="center", zorder=zorder, arrowprops=dict(arrowstyle="->", color=color, lw=1.2), **font)


def export(figure, stem, dpi=220):
    stem = ROOT / stem
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=dpi, facecolor="white")
    figure.savefig(stem.with_suffix(".pdf"), facecolor="white")
    return stem
