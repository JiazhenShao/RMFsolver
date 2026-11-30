"""Execute All_Plots_new cells 20, 25, 27 (isothermal analytical vs numerical) without a kernel."""
import json, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
nb = json.load(open(ROOT / "All_Plots_new.ipynb", encoding="utf-8"))
ns = {"__name__": "__main__"}
for i in (20, 25, 27):
    print(f"--- cell {i}")
    exec(compile("".join(nb["cells"][i]["source"]), f"cell{i}", "exec"), ns)
