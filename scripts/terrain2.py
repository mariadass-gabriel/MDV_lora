"""Terrain 2 : un LoRA par tâche (AdamW, D), fusion, puis apprentissage séquentiel OBQA -> BoolQ avec pénalités pondérées."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import ROOT, SIZES, SEEDS, run_batch  # noqa: E402

TASKS = ["obqa", "boolq", "winogrande_s"]
best = json.loads((ROOT / "results/grid/best.json").read_text())
dsel = json.loads((ROOT / "results/select/decision.json").read_text())["final"]
OMEGAS = ["uniform", "vartheta", "sqrt", "c", "fisher", "shuffle"]
LAMS = [0.1, 1.0, 10.0, 100.0]


def per_task():
    cfgs = []
    for s in SEEDS:
        for t in TASKS:
            cfgs.append(dict(name=f"t2_adamw_{t}_s{s}", method="adamw", hp=best["adamw"]["hp"], task=t, seed=s, eval="tasks", eval_tasks=TASKS, save_fisher=True, **SIZES))
            cfgs.append(dict(name=f"t2_d_{t}_s{s}", method="d", hp=dsel["hp"], schedule=dsel["schedule"], task=t, seed=s, eval="tasks", eval_tasks=TASKS, save_fisher=True, **SIZES))
    return run_batch(cfgs, "terrain2", "results/terrain2")


def sequential(seeds=SEEDS):
    cfgs = []
    for s in seeds:
        cfgs.append(dict(name=f"sq_none_s{s}", method="d", hp=dsel["hp"], schedule=dsel["schedule"], task="boolq", seed=s, eval="tasks", eval_tasks=["obqa", "boolq"],
                         seq=dict(**{"from": f"t2_d_obqa_s{s}"}, omega="none", lam=0.0), **SIZES))
        for om in OMEGAS:
            for lam in LAMS:
                cfgs.append(dict(name=f"sq_{om}_lam{lam:g}_s{s}", method="d", hp=dsel["hp"], schedule=dsel["schedule"], task="boolq", seed=s, eval="tasks", eval_tasks=["obqa", "boolq"],
                                 seq=dict(**{"from": f"t2_d_obqa_s{s}"}, omega=om, lam=lam), **SIZES))
    return run_batch(cfgs, "seq", "results/terrain2seq")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "per_task":
        per_task()
    elif what == "fusion":
        subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/fusion.py")] + [str(s) for s in SEEDS], cwd=ROOT)
    elif what == "seq":
        sequential()
