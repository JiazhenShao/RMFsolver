"""Plot saved limit evidence only; never run a physical calculation."""
# Tunable plotting parameters
FIGURE_SIZE = (7.2, 12.4)
DPI = 180
TITLE_FONT_SIZE = 19
AXIS_LABEL_FONT_SIZE = 18
TICK_LABEL_FONT_SIZE = 17
LEGEND_FONT_SIZE = 17
LINE_WIDTH = 2.2
MARKER_SIZE = 5
COLORS = ("#1768ac", "#c34b10")
LIMIT_COLOR = "#555555"
MEASURED_LINE_STYLE = "-"
PREDICTED_LINE_STYLE = "--"
LIMIT_LINE_STYLE = ":"
MARKER = "o"
X_LIMITS = (5e-13, 0.2)
X_TICKS = (1e-12, 1e-9, 1e-6, 1e-3, 1e-1)
X_SCALE = "log"
SPEED_Y_LIMITS = (0.84, 1.005)
SPEED_Y_TICKS = (0.85, 0.90, 0.95, 1.00)
DEFICIT_Y_LIMITS = (1e-5, 0.2)
DEFICIT_Y_TICKS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
DEFICIT_Y_SCALE = "log"
LEGEND_LOCATION = "lower left"
LEGEND_FRAME = False
GRID_ALPHA = 0.22
GRID_LINE_WIDTH = 0.7
LAYOUT_PAD = 1.2
PANEL_PAD = 2.0
TITLE_PAD = 12
TARGET_DISPLAY_WIDTH_PX = 640
TARGET_BODY_FONT_PX = 20
EXPORT_FORMATS = ("png", "pdf")
EXPORT_NAME = "positive-temperature-limit"

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
data = json.loads((OUT / "limit-results.json").read_text())
fig, axes = plt.subplots(2, 1, figsize=FIGURE_SIZE, dpi=DPI)
for case, color in zip(data["cases"], COLORS):
    rows = [row for row in case["temperatures"] if row["T_0plus"] > 0]
    temps = np.array([row["T_0plus"] for row in rows])
    speed = np.array([row["speed_m_s"] for row in rows])
    cold = case["cold"]["speed_m_s"]
    label = (rf"$T(0^-)={case['T_0minus']:.2f}$ MeV" + "\n"
             + rf"$n_B(0^-)/n_0={case['density_over_n0']:.3f}$")
    axes[0].plot(temps, speed/cold, color=color, linestyle=MEASURED_LINE_STYLE,
                 marker=MARKER, markersize=MARKER_SIZE, linewidth=LINE_WIDTH, label=label)
    axes[1].plot(temps, 1-speed/cold, color=color, linestyle=MEASURED_LINE_STYLE,
                 marker=MARKER, markersize=MARKER_SIZE, linewidth=LINE_WIDTH)
    axes[1].plot(temps, case["predicted_speed_deficit_over_T_third"]*temps**(1/3)/cold,
                 color=color, linestyle=PREDICTED_LINE_STYLE, linewidth=LINE_WIDTH,
                 label=r"Predicted $T(0^+)^{1/3}$" if color == COLORS[0] else None)

axes[0].axhline(1, color=LIMIT_COLOR, linestyle=LIMIT_LINE_STYLE, linewidth=LINE_WIDTH)
axes[0].set_title("Positive-temperature solutions\napproach the selected cold limit",
                  fontsize=TITLE_FONT_SIZE, pad=TITLE_PAD)
axes[0].set_ylabel("Speed / selected cold speed", fontsize=AXIS_LABEL_FONT_SIZE)
axes[0].set_ylim(*SPEED_Y_LIMITS)
axes[0].set_yticks(SPEED_Y_TICKS)
axes[1].set_title("Finite-temperature deficit\nfollows the cube-root law",
                  fontsize=TITLE_FONT_SIZE, pad=TITLE_PAD)
axes[1].set_ylabel("Fractional speed deficit", fontsize=AXIS_LABEL_FONT_SIZE)
axes[1].set_yscale(DEFICIT_Y_SCALE)
axes[1].set_ylim(*DEFICIT_Y_LIMITS)
axes[1].set_yticks(DEFICIT_Y_TICKS)
for ax in axes:
    ax.set_xscale(X_SCALE)
    ax.set_xlim(*X_LIMITS)
    ax.set_xticks(X_TICKS)
    ax.set_xlabel(r"Interface temperature $T(0^+)$ [MeV]", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(axis="both", which="both", labelsize=TICK_LABEL_FONT_SIZE)
    ax.minorticks_off()
    ax.grid(alpha=GRID_ALPHA, linewidth=GRID_LINE_WIDTH)
    ax.legend(loc=LEGEND_LOCATION, fontsize=LEGEND_FONT_SIZE, frameon=LEGEND_FRAME)
fig.tight_layout(pad=LAYOUT_PAD, h_pad=PANEL_PAD)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
visible_text = [artist for artist in fig.findobj(matplotlib.text.Text)
                if artist.get_visible() and artist.get_text()]
minimum_font = min(artist.get_fontsize() for artist in visible_text)
embedded_font = minimum_font*TARGET_DISPLAY_WIDTH_PX/(72*FIGURE_SIZE[0])
assert embedded_font >= TARGET_BODY_FONT_PX
clipped = []
for artist in visible_text:
    bbox = artist.get_window_extent(renderer)
    if bbox.x0 < 0 or bbox.y0 < 0 or bbox.x1 > fig.bbox.width or bbox.y1 > fig.bbox.height:
        clipped.append(artist.get_text())
assert not clipped, clipped
for extension in EXPORT_FORMATS:
    fig.savefig(OUT / (EXPORT_NAME + "." + extension), dpi=DPI)
plt.close(fig)
with Image.open(OUT / (EXPORT_NAME + ".png")) as img:
    height = round(img.height*TARGET_DISPLAY_WIDTH_PX/img.width)
    img.resize((TARGET_DISPLAY_WIDTH_PX, height)).save("/private/tmp/nsm-cold-limit-preview.png")
(OUT / "font-validation.json").write_text(json.dumps(dict(
    minimum_font_pt=minimum_font, target_width_px=TARGET_DISPLAY_WIDTH_PX,
    body_font_px=TARGET_BODY_FONT_PX, minimum_embedded_font_px=embedded_font,
    visible_text_count=len(visible_text), clipped_text=clipped), indent=2)+"\n")
