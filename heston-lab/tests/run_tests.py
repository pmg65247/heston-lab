"""Minimal test runner for environments without pytest:  python tests/run_tests.py [filter]

The tests are plain ``assert`` functions, so ``pytest`` runs them unchanged.
"""
import importlib.util
import pathlib
import sys
import time
import traceback

root = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "src"))
flt = sys.argv[1] if len(sys.argv) > 1 else ""

passed = failed = 0
for path in sorted(root.glob("test_*.py")):
    if flt and flt not in path.name:
        continue
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        t0 = time.time()
        try:
            getattr(mod, name)()
            passed += 1
            print(f"PASS  {path.stem}::{name}  ({time.time() - t0:.1f}s)")
        except Exception:
            failed += 1
            print(f"FAIL  {path.stem}::{name}  ({time.time() - t0:.1f}s)")
            traceback.print_exc()
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
