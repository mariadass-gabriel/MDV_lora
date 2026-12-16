"""Exécute séquentiellement (un processus par run) tous les configs d'un dossier ou d'un motif ; saute les runs déjà faits."""
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
pattern = sys.argv[1]
files = sorted(glob.glob(str(ROOT / pattern)))
t0 = time.time()
for i, f in enumerate(files):
    cfg = json.loads(Path(f).read_text())
    out = ROOT / cfg.get("out", "results/runs") / f"{cfg['name']}.json"
    if out.exists():
        continue
    t1 = time.time()
    r = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/run.py"), "--config", f], cwd=ROOT, capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if l.startswith("écrit") or "NaN" in l]
    print(f"[{i + 1}/{len(files)}] {cfg['name']} {time.time() - t1:.0f}s rc={r.returncode} {tail[-1:] }", flush=True)
    if r.returncode != 0:
        print(r.stderr[-1500:], flush=True)
print(f"fini en {time.time() - t0:.0f}s")
