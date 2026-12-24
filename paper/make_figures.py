"""Make every figure of the paper: python paper/make_figures.py

Output goes to paper/output/, with the file names used in the arXiv source.
"""
import argparse
import importlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")

import common  # noqa: E402
from common import HERE, output_path  # noqa: E402

TEX_SOURCE = HERE / "fig2_boundary_illustration.tex"


def fig1():
    """Hand-drawn schematic without a source file: copied, not computed."""
    path = output_path("pressure_mu_pos.pdf")
    shutil.copyfile(HERE / "published" / "pressure_mu_pos.pdf", path)
    print(f"copied {path}")


def fig2():
    if shutil.which("pdflatex") is None:
        print("skipped: pdflatex not found (install TeX Live, or use paper/published/boundary_illustration.pdf)")
        return
    with tempfile.TemporaryDirectory() as folder:
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                              f"-output-directory={folder}", str(TEX_SOURCE)],
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError("pdflatex failed:\n" + run.stdout[-2000:])
        path = output_path("boundary_illustration.pdf")
        shutil.copyfile(Path(folder) / (TEX_SOURCE.stem + ".pdf"), path)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=common.DATA,
                        help="folder with the five scan tables (default paper/data)")
    parser.add_argument("--skip-tex", action="store_true", help="skip Fig. 2, which needs pdflatex")
    options = parser.parse_args()
    common.DATA = options.data
    print("Fig. 1")
    fig1()
    if not options.skip_tex:
        print("Fig. 2")
        fig2()
    for number, module in ((3, "fig3_isothermal_trajectory"), (4, "fig4_adiabatic_trajectory"),
                           (5, "fig5_adiabatic_profile")):
        print(f"Fig. {number}")
        importlib.import_module(module).draw()
    import adiabatic_contours
    import isothermal_contours
    for number, module, name, comparison in (
            (6, isothermal_contours, "isothermal_numerical_contour.pdf", False),
            (7, adiabatic_contours, "adiabatic_numerical_contour.pdf", False),
            (8, isothermal_contours, "isothermal_num_ana_comparison.pdf", True),
            (9, adiabatic_contours, "adiabatic_num_ana_comparison.pdf", True)):
        print(f"Fig. {number}")
        module.draw(name, comparison)


if __name__ == "__main__":
    main()
