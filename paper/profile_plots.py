"""Helpers shared by the profile figures (Figs. 3-5)."""
import io
import re

BODY_FONT = "cmr10"            # Computer Modern Roman, the paper's body font
BODY_FONT_SIZE_PT = 10.1       # size as printed in the paper
COLUMN_WIDTH_PT = 246.0        # the paper scales each figure to this width
NUMERICAL_COLOR = "#c62828"


def print_scale(figure, pad_inches):
    """Exported page width over the paper's column width.

    A font set to (printed size) * print_scale prints at the intended size.
    """
    page = io.BytesIO()
    figure.savefig(page, format="pdf", bbox_inches="tight", pad_inches=pad_inches)
    width = re.search(rb"/MediaBox\s*\[\s*\S+\s+\S+\s+(\S+)", page.getvalue()).group(1)
    return float(width) / COLUMN_WIDTH_PT
