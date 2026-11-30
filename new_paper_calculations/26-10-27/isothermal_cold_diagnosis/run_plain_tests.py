"""Run a pytest-style module's bare test_* functions without pytest (not installed in the venv).
Usage: run_plain_tests.py <code_root> <log> ; code_root decides which RMFsolver is imported."""
import sys, time, inspect, traceback, importlib.util
root, log = sys.argv[1], sys.argv[2]
sys.path[:0] = ["local_analysis_results/26-10-02/runtime/scipy-1.18.1-cpython-312-darwin-arm64", root]
import RMFsolver
spec = importlib.util.spec_from_file_location("legacy_tests", root + "/tests/test_phase_velocity.py")
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
with open(log, "w") as out:
    out.write(f"RMFsolver from {RMFsolver.__file__}\n"); out.flush()
    for name, fn in sorted(inspect.getmembers(module, inspect.isfunction)):
        if not name.startswith("test_") or fn.__module__ != "legacy_tests":
            continue
        if inspect.signature(fn).parameters:
            out.write(f"SKIP {name} (needs fixtures {list(inspect.signature(fn).parameters)})\n"); out.flush(); continue
        t = time.perf_counter()
        try:
            fn(); status = "PASS"
        except Exception as exc:
            status = f"FAIL {type(exc).__name__}: {str(exc)[:120]}"
        out.write(f"{status.split()[0]} {name} {time.perf_counter()-t:.1f}s {status[5:] if status != 'PASS' else ''}\n"); out.flush()
    out.write("DONE\n")
