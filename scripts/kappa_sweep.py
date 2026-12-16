"""Balayage exploratoire de kappa (PREREGISTRATION.md A4). Un processus par run ; un run avec JSON final n'est pas relancé.

Phase 1 : kappa x lr x graines, theta appris. Phase 2 : au lr de plus petite NLL val-cal par kappa, theta mélangé et constant."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import ROOT, SIZES, SEEDS, cfg_path  # noqa: E402

KAPPAS, LRS, H0 = [0.03, 0.01, 0.003], [0.003, 0.01, 0.03], 3e-4
VARIANTS = {"appris": "real", "melange": "shuffle", "constant": "const_layer"}
EXPECTED_S = 75
LIMIT_S = 3 * EXPECTED_S
OUT = "results/kappa"


def config(kappa, lr, seed, variant="appris"):
    hp = dict(kappa=kappa, lr=lr, h0=H0)
    if variant != "appris":
        hp["theta_mode"] = VARIANTS[variant]
    tag = "" if variant == "appris" else f"_{variant}"
    return dict(name=f"k4_k{kappa:g}_lr{lr:g}{tag}_s{seed}", method="d", hp=hp, schedule="cosine", task="obqa", seed=seed, out=OUT, **SIZES)


def run(cfgs, label):
    timeouts = []
    for i, c in enumerate(cfgs):
        p = cfg_path("kappa", c["name"])
        p.write_text(json.dumps(c, indent=1))
        if (ROOT / OUT / f"{c['name']}.json").exists():
            print(f"[{label} {i + 1}/{len(cfgs)}] {c['name']} déjà fait", flush=True)
            continue
        t0 = time.time()
        try:
            r = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/kappa_run.py"), "--config", str(p)], cwd=ROOT, capture_output=True, text=True, timeout=LIMIT_S)
        except subprocess.TimeoutExpired:
            print(f"[{label} {i + 1}/{len(cfgs)}] {c['name']} ARRETE : plus de {LIMIT_S}s, sauté", flush=True)
            timeouts.append(c["name"])
            continue
        print(f"[{label} {i + 1}/{len(cfgs)}] {c['name']} {time.time() - t0:.0f}s rc={r.returncode}", flush=True)
        if r.returncode != 0:
            print(r.stderr[-1200:], flush=True)
    return timeouts


def load(name):
    f = ROOT / OUT / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def select():
    """lr par kappa : plus petite NLL val-cal moyenne ; seuls les lr dont les 3 graines ont fini sans NaN sont comparés."""
    sel = {}
    for k in KAPPAS:
        cal = {}
        for lr in LRS:
            rs = [load(config(k, lr, s)["name"]) for s in SEEDS]
            if all(r and r["status"] == "ok" for r in rs):
                cal[f"{lr:g}"] = float(np.mean([r["eval"]["cal_nll_T"] for r in rs]))
        best = min(cal, key=cal.get) if cal else None
        sel[f"{k:g}"] = dict(cal_nll=cal, lr=float(best) if best else None, au_bord=bool(best and float(best) in (min(LRS), max(LRS))))
    return sel


def main():
    t0 = time.time()
    timeouts = run([config(k, lr, s) for s in SEEDS for k in KAPPAS for lr in LRS], "grille")
    sel = select()
    (ROOT / OUT).mkdir(parents=True, exist_ok=True)
    (ROOT / OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    print("selection", json.dumps(sel), flush=True)
    timeouts += run([config(k, sel[f"{k:g}"]["lr"], s, v) for s in SEEDS for k in KAPPAS if sel[f"{k:g}"]["lr"] for v in ("melange", "constant")], "ablations")
    (ROOT / OUT / "timeouts.json").write_text(json.dumps(timeouts))
    print(f"KAPPA_TERMINE {time.time() - t0:.0f}s, {len(timeouts)} run(s) sauté(s)", flush=True)


if __name__ == "__main__":
    main()
