from pathlib import Path
import sys
import numpy as np

ISO_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "RMFsolver/phase_velocity.py").is_file())
ISO_WORKFLOW = ISO_ROOT / "new_paper_calculations/26-10-27/isothermal"
ISO_SCIPY_RUNTIME = ISO_ROOT / "local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64"
if "scipy" not in sys.modules and ISO_SCIPY_RUNTIME.is_dir():
    sys.path.insert(0, str(ISO_SCIPY_RUNTIME))   # the venv SciPy wheel does not load on macOS 27
for iso_path in (ISO_WORKFLOW, ISO_WORKFLOW / "highT"):
    if str(iso_path) not in sys.path:
        sys.path.insert(0, str(iso_path))
import _iso_common as iso_common
import _iso_plot as iso_plot
import _iso_xi as iso_xi
import build_boundary_curves as iso_boundary_curves

iso_payloads = {f"{method}_{panel}": iso_common.load(ISO_WORKFLOW / f"{panel}/isothermal-{panel}-{method}.npy")
                for method in ("numerical", "analytic") for panel in ("highT", "lowT")}
for panel in ("highT", "lowT"):
    numerical, analytic = iso_payloads[f"numerical_{panel}"], iso_payloads[f"analytic_{panel}"]
    assert numerical["mesh"]["fingerprint"] == analytic["mesh"]["fingerprint"], panel
    assert numerical["identity"]["sources"] == analytic["identity"]["sources"], panel
    for name, payload in (("numerical", numerical), ("analytic", analytic)):
        statuses = payload["status"].astype(str)
        print(f"{panel} {name}: { {s: int(np.sum(statuses == s)) for s in np.unique(statuses)} }")
iso_boundaries = iso_boundary_curves.load(iso_payloads["numerical_highT"]["mesh"]["boundaries"])
iso_xi_caches = {panel: iso_xi.build_cache(iso_payloads[f"analytic_{panel}"]) for panel in ("highT", "lowT")}
iso_xi_cache_lowT = iso_xi_caches["lowT"]