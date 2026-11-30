"""Refresh the example calculation, both profiles and manuscript Figures 3-5."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("module://matplotlib_inline.backend_inline")
from matplotlib_inline.backend_inline import flush_figures
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import select_figure_formats
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "All_Plots_new.ipynb"
nb = nbformat.read(path, as_version=4)
ids = {"matched-boundary-profile-solves", "adiabatic-boundary-profile",
       "isothermal-boundary-profile", "d2fe5fc9"}
ids.update(cell.id for cell in nb.cells if cell.cell_type == "code"
           and 'OUTPUT_PDF = "Latex_writting/Hydrodynamical combustion/Plots/isothermal_muB_muK_plane.pdf"' in cell.source)
if "--adiabatic-only" in sys.argv:
    ids = {"matched-boundary-profile-solves", "adiabatic-boundary-profile", "d2fe5fc9"}
if "--trajectory-only" in sys.argv:
    ids = {"d2fe5fc9"}
shell = InteractiveShell.instance()
select_figure_formats(shell, {"png"})
shell.execution_count = 1 + max((cell.get("execution_count") or 0 for cell in nb.cells), default=0)
for cell in nb.cells:
    if cell.id not in ids:
        continue
    print("Executing", cell.id, flush=True)
    with capture_output(stdout=True, stderr=True, display=True) as capture:
        result = shell.run_cell(cell.source, store_history=True)
        flush_figures()
    if result.error_before_exec or result.error_in_exec:
        print(capture.stdout, capture.stderr)
        raise result.error_before_exec or result.error_in_exec
    cell.outputs = [nbformat.v4.new_output("stream", name=name, text=getattr(capture, name))
                    for name in ("stdout", "stderr") if getattr(capture, name)]
    cell.outputs += [nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata)
                     for item in capture.outputs]
    cell.execution_count = shell.execution_count - 1
    cell.metadata.pop("execution", None)
    print(capture.stdout, flush=True)
nbformat.validate(nb)
nbformat.write(nb, path)
