"""Execute only the matched profile cells and retain their notebook outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("module://matplotlib_inline.backend_inline")
from matplotlib_inline.backend_inline import flush_figures
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import select_figure_formats
from IPython.utils.capture import capture_output


ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "All_Plots_new.ipynb"
notebook = nbformat.read(path, as_version=4)
ids = ("matched-boundary-profile-solves", "adiabatic-boundary-profile", "isothermal-boundary-profile")
shell = InteractiveShell.instance()
select_figure_formats(shell, {"png"})
shell.execution_count = 1 + max((cell.get("execution_count") or 0 for cell in notebook.cells), default=0)
for cell in notebook.cells:
    if cell.id not in ids:
        continue
    print("Executing", cell.id, flush=True)
    with capture_output(stdout=True, stderr=True, display=True) as captured:
        result = shell.run_cell(cell.source, store_history=True)
        flush_figures()
    if result.error_before_exec or result.error_in_exec:
        print(captured.stdout, captured.stderr)
        raise result.error_before_exec or result.error_in_exec
    cell.outputs = []
    for name in ("stdout", "stderr"):
        content = getattr(captured, name)
        if content:
            cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=content))
    for item in captured.outputs:
        cell.outputs.append(nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata))
    cell.execution_count = shell.execution_count - 1
    cell.metadata.pop("execution", None)
    print(captured.stdout.strip(), flush=True)
nbformat.validate(notebook)
nbformat.write(notebook, path)
print("Saved the two refreshed profile figures in All_Plots_new.ipynb")
