"""Aides communes : écriture des configs, exécution séquentielle (un processus par run), lecture des résultats."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SIZES = dict(n_train=240, epochs=4, bs=8)  # fixées après le pilote (DECISIONS.md, PREREGISTRATION.md amendement A1)
SEEDS = [0, 1, 2]


def cfg_path(phase, name):
    d = ROOT / "configs" / phase
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.json"


def run_batch(cfgs, phase, out):
    """cfgs : liste de dicts avec 'name'. Écrit les configs, lance celles sans JSON final, renvoie {name: résultat}."""
    t0 = time.time()
    res = {}
    for i, c in enumerate(cfgs):
        c = dict(c, out=out)
        p = cfg_path(phase, c["name"])
        p.write_text(json.dumps(c, indent=1))
        o = ROOT / out / f"{c['name']}.json"
        if not o.exists():
            t1 = time.time()
            r = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/run.py"), "--config", str(p)], cwd=ROOT, capture_output=True, text=True)
            print(f"[{phase} {i + 1}/{len(cfgs)}] {c['name']} {time.time() - t1:.0f}s rc={r.returncode}", flush=True)
            if r.returncode != 0:
                print(r.stderr[-1200:], flush=True)
                continue
        res[c["name"]] = json.loads(o.read_text())
    print(f"[{phase}] batch {time.time() - t0:.0f}s", flush=True)
    return res


def mean_std(vals):
    v = np.array(vals, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
