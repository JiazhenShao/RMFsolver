"""Refresh only the two adiabatic contour cells; isothermal cells have their own updater."""
import importlib.util
from pathlib import Path
import re

import matplotlib
import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UPDATER = ROOT / "new_paper_calculations/26-10-27/isothermal/update_all_plots_new.py"


def main():
    import sys
    sys.path.insert(0, str(UPDATER.parent))
    spec = importlib.util.spec_from_file_location("iso_notebook_update", UPDATER)
    updater = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(updater)
    path = ROOT / "All_Plots_new.ipynb"
    before = path.stat().st_mtime_ns
    notebook = nbformat.read(path, as_version=4)
    selected = [cell for cell in notebook.cells if cell.get("id") in
                ("a1d69a14", "t0plus0p1-three-method")]
    assert len(selected) == 2
    colors = updater.CONTOUR_PALETTES[7]   # replaced cividis (MGA, 2026-11-08)
    for cell in selected:
        source = cell.source
        source = re.sub(r"# (?:Manuscript font standard|All text prints).*?# a font prints[^\n]*", updater.FONT_NOTE,
                        source, count=1, flags=re.S)
        source = re.sub(r"^VELOCITY_CONTOUR_COLORS = .*", f"VELOCITY_CONTOUR_COLORS = {colors!r}",
                        source, flags=re.M)
        source = re.sub(r"^((?:BANDED_)?CONTOUR_LABEL_FONT_SIZE) = .*", r"\1 = 17", source, flags=re.M)   # 13 pt too small, 19-21 pt too big (user, 2026-11-06)
        if "CONTOUR_LABEL_COLOR =" not in source:
            source = source.replace('CONTOUR_LABEL_FORMAT = "%g"',
                                    'CONTOUR_LABEL_COLOR = "0.10"\nCONTOUR_LABEL_FORMAT = "%g"')
            source = source.replace("fmt=CONTOUR_LABEL_FORMAT,", "fmt=CONTOUR_LABEL_FORMAT, colors=CONTOUR_LABEL_COLOR,")
        source = re.sub(r"^CONTOUR_LABEL_TEMPERATURES = .*",
                        "CONTOUR_LABEL_TEMPERATURES = {50.: 25., 100.: 45., 200.: 60., 500.: 65., 1000.: 75., 2000.: 100., 5000.: 95.}",
                        source, flags=re.M)
        source = source.replace('EXCLUDED_REGION_COLOR = "0.72"',
                                'INNER_REGION_COLOR = "#dceaf3"\nOUTER_REGION_COLOR = "#f4dcc8"')
        source = source.replace("color=EXCLUDED_REGION_COLOR", "color=INNER_REGION_COLOR", 1)
        source = source.replace("color=EXCLUDED_REGION_COLOR", "color=OUTER_REGION_COLOR", 1)
        if "label.set_fontfamily" not in source:
            source = re.sub(r"^( +)label\.set_bbox\(dict\(",
                            r"\1label.set_fontfamily(LABEL_FONT_FAMILY)\n\1label.set_bbox(dict(", source, flags=re.M)
        source = source.replace("TITLE = 'Adiabatic numerical speed", "TITLE = 'Adiabatic speed")   # MGA, 2026-11-08
        cell.source = source
    updater.execute(selected)
    if path.stat().st_mtime_ns != before:
        raise RuntimeError("Notebook changed during execution; rerun without overwriting those changes")
    nbformat.write(notebook, path)
    print("Updated and executed the two adiabatic contour cells")


if __name__ == "__main__":
    main()
