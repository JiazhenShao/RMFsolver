"""Append and execute the example adiabatic-profile cells in 26-10-26.ipynb.

Reruns replace only the cells tagged TAG. Cell 1 is executed first because it
defines ROOT, the saved nonrelativistic scan and its plot transform.
"""
from pathlib import Path
import shutil

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import select_figure_formats
from IPython.utils.capture import capture_output
import matplotlib

matplotlib.use('module://matplotlib_inline.backend_inline')
from matplotlib_inline.backend_inline import flush_figures

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NOTEBOOK = ROOT / '26-10-26.ipynb'
TAG = 'adiabatic-example-profile'

MARKDOWN = r"""## Example adiabatic profile at $T(0^+)=0.1\,\mathrm{MeV}$

A single new calculation with `solve_front_adiabatic_slow`, the nonrelativistic full numerical solver with the revised weak rate and $\alpha_s=0.4$, using the same calibration, EOS and solver controls as the contour scan above.
The upstream state is $n_B(0^-)=3.5\,n_0$, $T(0^-)=0.1\,\mathrm{MeV}$; the flux guess comes from the nearest saved scan point.
For $x<0$ the nuclear matter is uniform at its upstream state, since no conversion or diffusion happens there.
$\mu_K=\mu_d-\mu_s$ is not defined in nuclear matter, so that panel has no $x<0$ curve.
With massless quarks at fixed $P$ and $h/n_B$, $h=4(P+B)$ keeps $n_B$, and therefore $u$, constant for $x>0$; both jump only at the interface."""

CODE = r'''# Tunable plotting parameters
LAYOUT = "constrained"
FIGURE_SIZE = (8.0, 10.6)
FIGURE_DPI = 160
EXPORT_DPI = 220
EXPORT_FORMATS = ("png", "pdf")
BACKGROUND_COLOR = "white"
FONT_FAMILY = "DejaVu Sans"
MATH_FONTSET = "cm"
PANEL_ROWS, PANEL_COLUMNS = 3, 2
TITLE = "Adiabatic numerical profile"
TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 18
TICK_LABEL_FONT_SIZE = 16
LEGEND_FONT_SIZE = 16
ANNOTATION_FONT_SIZE = 16
LINE_WIDTH = 2.2
NUCLEAR_COLOR = "#1f77b4"
QUARK_COLOR = "#d62728"
NUCLEAR_SHADE_COLOR = "#1f77b4"
NUCLEAR_SHADE_ALPHA = .08
INTERFACE_COLOR = "0.35"
INTERFACE_LINE_STYLE = ":"
INTERFACE_LINE_WIDTH = 1.4
ZERO_LINE_COLOR = "0.15"
ZERO_LINE_STYLE = "-"
ZERO_LINE_WIDTH = .9
X_LIMITS_NM = (-100., 400.)
X_TICKS_NM = (-100., 0., 100., 200., 300., 400.)
X_LABEL = r"$x$ [nm]"
Y_MARGIN = .12
Y_TICK_COUNT = 4
TICK_DIRECTION = "in"
TICK_LENGTH = 4
TICK_WIDTH = .9
TICKS_TOP = True
TICKS_RIGHT = True
SPINE_LINE_WIDTH = .8
LEGEND_LOCATION = "outside upper center"
LEGEND_COLUMNS = 3
LEGEND_FRAME = False
LEGEND_HANDLE_LENGTH = 2.0
UNDEFINED_LABEL = "undefined"
OUTPUT_STEM = "local_analysis_results/26-10-26/adiabatic-example-profile-T0plus0p1"

# Example upstream state and solver controls (same as the contour scan)
EXAMPLE_NB_0MINUS_OVER_N0 = 3.5
EXAMPLE_T_0MINUS_MEV = .1
EXAMPLE_T_0PLUS_MEV = .1
SCAN_SETTINGS = nonrel["run_identity"]["settings"]
# Only the table-refinement failure is retried with stricter path tolerances, as in the scan wrapper.
PATH_RTOL_FACTORS = (1., .5, .2, .1)
TABLE_FAILURE = "Slow-front EOS/diffusion table did not converge"

import sys
import time
from matplotlib.ticker import MaxNLocator

SCIPY_RUNTIME = ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if "scipy" not in sys.modules and SCIPY_RUNTIME.is_dir():
    sys.path.insert(0, str(SCIPY_RUNTIME))   # the venv SciPy wheel does not load on macOS 27
from RMFsolver import phase_velocity, constants

calibration = nonrel["calibration"]
n0 = calibration["n0_MeV3"]
speed_m_s = constants.c_km * 1e3
distance = (((NR_BASE[0] - EXAMPLE_NB_0MINUS_OVER_N0) / TRANSFORM["density_scale_over_n0"])**2
            + ((NR_BASE[1] - EXAMPLE_T_0MINUS_MEV) / TRANSFORM["temperature_scale_MeV"])**2)
nearest = np.unravel_index(np.argmin(distance), distance.shape)
jB_guess = float(nonrel["numerical_outward_jB_grid"][nearest][0])

started = time.perf_counter()
for factor in PATH_RTOL_FACTORS:
    front = phase_velocity.solve_front_adiabatic_slow(
        EXAMPLE_T_0MINUS_MEV, EXAMPLE_NB_0MINUS_OVER_N0 * n0, calibration["B14_MeV"],
        T_0plus=EXAMPLE_T_0PLUS_MEV, ms=nonrel["run_identity"]["ms"], NM_type=nonrel["run_identity"]["NM_type"],
        tail_eps=SCAN_SETTINGS["tail_eps"], n_mesh=SCAN_SETTINGS["n_mesh"], tol_bvp=SCAN_SETTINGS["tol_bvp"],
        max_nodes=SCAN_SETTINGS["max_nodes"], kappa_factor=SCAN_SETTINGS["kappa_factor"],
        path_rtol=SCAN_SETTINGS["path_rtol"] * factor, jB_guess=jB_guess, return_profile=True)
    if front["success"] or front["message"] != TABLE_FAILURE:
        break
runtime = time.perf_counter() - started
assert front["success"], front["message"]
assert front["hydrodynamic_model"] == nonrel["hydrodynamic_model"] and front["closure"] == nonrel["closure"]
assert front["alpha_s"] == nonrel["alpha_s"] == .4 and front["rate_approximation"] == nonrel["rate_approximation"]
assert max(front["conservation_errors"].values()) < 1e-8

x_nm = np.asarray(front["x"]) * constants.MeV_fm * 1e-6
PANELS = (   # quark profile for x>0, uniform nuclear value for x<0 (None: undefined)
    (r"$T$ [MeV]", front["T"], front["T_0minus"]),
    (r"$a=n_K/n_B$", front["a"], front["a_0minus"]),
    (r"$n_B/n_0$", np.asarray(front["nB"]) / n0, front["nB_0minus"] / n0),
    (r"$u$ [m/s]", np.asarray(front["u"]) * speed_m_s, front["u_0minus"] * speed_m_s),
    (r"$\mu_B$ [MeV]", front["muB"], front["muB_0minus"]),
    (r"$\mu_K$ [MeV]", front["muK"], None),
)

with plt.rc_context({"font.family": FONT_FAMILY, "mathtext.fontset": MATH_FONTSET}):
    figure, axes = plt.subplots(PANEL_ROWS, PANEL_COLUMNS, figsize=FIGURE_SIZE, dpi=FIGURE_DPI,
                                layout=LAYOUT, sharex=True, facecolor=BACKGROUND_COLOR)
    for axis, (label, quark, nuclear) in zip(axes.flat, PANELS):
        quark = np.asarray(quark, dtype=float)
        axis.axvspan(X_LIMITS_NM[0], 0., color=NUCLEAR_SHADE_COLOR, alpha=NUCLEAR_SHADE_ALPHA, linewidth=0)
        axis.axvline(0., color=INTERFACE_COLOR, linestyle=INTERFACE_LINE_STYLE, linewidth=INTERFACE_LINE_WIDTH)
        axis.plot(x_nm, quark, color=QUARK_COLOR, linewidth=LINE_WIDTH)
        if nuclear is None:
            axis.text(X_LIMITS_NM[0] / 2, .5, UNDEFINED_LABEL, transform=axis.get_xaxis_transform(),
                      rotation=90, ha="center", va="center", fontsize=ANNOTATION_FONT_SIZE, color=NUCLEAR_COLOR)
            values = quark[x_nm <= X_LIMITS_NM[1]]
        else:
            axis.plot((X_LIMITS_NM[0], 0.), (nuclear, nuclear), color=NUCLEAR_COLOR, linewidth=LINE_WIDTH)
            values = np.append(quark[x_nm <= X_LIMITS_NM[1]], nuclear)
        span = max(np.ptp(values), 1e-6 * max(abs(values).max(), 1.))
        y_limits = (values.min() - Y_MARGIN * span, values.max() + Y_MARGIN * span)
        axis.set_ylim(y_limits)
        if y_limits[0] < 0 < y_limits[1]:   # n_B, u and mu_B stay far from zero
            axis.axhline(0., color=ZERO_LINE_COLOR, linestyle=ZERO_LINE_STYLE, linewidth=ZERO_LINE_WIDTH, zorder=1)
        axis.set_ylabel(label, fontsize=AXIS_LABEL_FONT_SIZE)
        axis.yaxis.set_major_locator(MaxNLocator(Y_TICK_COUNT))
        axis.tick_params(direction=TICK_DIRECTION, top=TICKS_TOP, right=TICKS_RIGHT, length=TICK_LENGTH,
                         width=TICK_WIDTH, labelsize=TICK_LABEL_FONT_SIZE)
        for spine in axis.spines.values():
            spine.set_linewidth(SPINE_LINE_WIDTH)
    axes[0, 0].set(xlim=X_LIMITS_NM, xticks=X_TICKS_NM)
    for axis in axes[-1]:
        axis.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_FONT_SIZE)
    title = (rf"{TITLE}: $n_B(0^-)={EXAMPLE_NB_0MINUS_OVER_N0:g}\,n_0$, $T(0^-)={EXAMPLE_T_0MINUS_MEV:g}$ MeV"
             "\n" rf"$T(0^+)={EXAMPLE_T_0PLUS_MEV:g}$ MeV, $u(0^-)={front['u_0minus'] * speed_m_s:.0f}$ m/s")
    figure.legend(handles=[Line2D([], [], color=NUCLEAR_COLOR, linewidth=LINE_WIDTH, label=r"Nuclear, $x<0$"),
                           Line2D([], [], color=QUARK_COLOR, linewidth=LINE_WIDTH, label=r"Quark, $x>0$"),
                           Line2D([], [], color=INTERFACE_COLOR, linestyle=INTERFACE_LINE_STYLE,
                                  linewidth=INTERFACE_LINE_WIDTH, label="Interface")],
                  loc=LEGEND_LOCATION, ncols=LEGEND_COLUMNS, fontsize=LEGEND_FONT_SIZE, title=title,
                  title_fontsize=TITLE_FONT_SIZE, frameon=LEGEND_FRAME, handlelength=LEGEND_HANDLE_LENGTH)
    output = ROOT / OUTPUT_STEM
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in EXPORT_FORMATS:
        figure.savefig(output.with_suffix("." + extension), dpi=EXPORT_DPI, facecolor=BACKGROUND_COLOR)
    print(f"Solved in {runtime:.1f} s with path_rtol={front['path_rtol']:.1e} "
          f"(flux guess from scan point {tuple(int(i) for i in nearest)})")
    print(f"u(0-) = {front['u_0minus'] * speed_m_s:.2f} m/s, a(0+) = {front['a_0plus']:.4f}, "
          f"T(inf) = {front['T_inf']:.2f} MeV, nB(0+)/n0 = {front['nB_0plus'] / n0:.3f}")
    print("Max conservation error:", f"{max(front['conservation_errors'].values()):.1e};",
          "BVP RMS residual:", f"{front['bvp_max_rms_residual']:.1e}")
    print("Saved", output)
    plt.show()
'''


def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    backup = HERE / '26-10-26.before-example-profile.ipynb'
    if not backup.exists():
        shutil.copy2(NOTEBOOK, backup)
    notebook.cells = [c for c in notebook.cells if TAG not in c.metadata.get('tags', [])]
    new = [nbformat.v4.new_markdown_cell(MARKDOWN), nbformat.v4.new_code_cell(CODE)]
    for cell in new:
        cell.metadata['tags'] = [TAG]
    notebook.cells.extend(new)

    shell = InteractiveShell.instance()
    select_figure_formats(shell, {'png'})
    shell.execution_count = 1 + max((c.get('execution_count') or 0 for c in notebook.cells), default=0)
    with capture_output(stdout=True, stderr=True, display=True):
        result = shell.run_cell(notebook.cells[1].source, store_history=False)
    if result.error_before_exec or result.error_in_exec:
        raise result.error_before_exec or result.error_in_exec
    cell = new[1]
    with capture_output(stdout=True, stderr=True, display=True) as captured:
        result = shell.run_cell(cell.source, store_history=True)
        flush_figures()
    if result.error_before_exec or result.error_in_exec:
        print(captured.stdout, captured.stderr)
        raise result.error_before_exec or result.error_in_exec
    outputs = []
    if captured.stdout:
        outputs.append(nbformat.v4.new_output('stream', name='stdout', text=captured.stdout))
    if captured.stderr:
        outputs.append(nbformat.v4.new_output('stream', name='stderr', text=captured.stderr))
    for item in captured.outputs:
        outputs.append(nbformat.v4.new_output('display_data', data=item.data, metadata=item.metadata))
    cell.outputs = outputs
    cell.execution_count = shell.execution_count - 1
    print(captured.stdout.strip())
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)
    print('Appended and executed', len(new), 'cells in', NOTEBOOK)


if __name__ == '__main__':
    main()
