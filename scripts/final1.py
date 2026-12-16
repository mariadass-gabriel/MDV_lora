"""Terrain 1, évaluations complètes (val-éval) des configurations retenues, graines 0 à 2, plus ablations de ϑ."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import ROOT, SIZES, SEEDS, run_batch  # noqa: E402

best = json.loads((ROOT / "results/grid/best.json").read_text())
dsel = json.loads((ROOT / "results/select/decision.json").read_text())["final"]
D_HP, D_SCHED = dsel["hp"], dsel["schedule"]
LAB = {
    "adamw": dict(method="adamw", hp=best["adamw"]["hp"], also_laplace=True),
    "ivon": dict(method="ivon", hp=best["ivon"]["hp"]),
    "ucbopt": dict(method="ucbopt", hp=best["ucbopt"]["hp"]),
    "adapt": dict(method="adapt", hp=best["adapt"]["hp"]),
    "diag": dict(method="diag", hp=best["diag"]["hp"]),
    "diag_hi": dict(method="diag", hp=dict(best["diag"]["hp"], mode="cap_hi")),
    "diag_lo": dict(method="diag", hp=dict(best["diag"]["hp"], mode="cap_lo")),
    "d": dict(method="d", hp=D_HP, schedule=D_SCHED),
    "d_shuffle": dict(method="d", hp=dict(D_HP, theta_mode="shuffle"), schedule=D_SCHED),
    "d_const": dict(method="d", hp=dict(D_HP, theta_mode="const_layer"), schedule=D_SCHED),
}
if __name__ == "__main__":
    cfgs = [dict(name=f"f1_{lab}_s{s}", seed=s, eval="full", **SIZES, **c) for s in SEEDS for lab, c in LAB.items()]
    run_batch(cfgs, "final1", "results/terrain1")
