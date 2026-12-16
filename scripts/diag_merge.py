"""Dispersion des importances utilisées en fusion et en séquentiel (normalisées à moyenne 1) : coefficient de variation, 5 % et 95 %.
Lit results/ckpt/t2_d_*.pt ; écrit results/diag/importance_spread.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.merge import importance  # noqa: E402

TASKS = ["obqa", "boolq", "winogrande_s"]
SEEDS = [0, 1, 2]


def shapes():
    """24 couches x (q_proj A, B ; v_proj A, B), rang 8, dimensions de Qwen2.5-0.5B (q : 896 -> 896 ; v : 896 -> 128)."""
    out = []
    for _ in range(24):
        out += [torch.empty(8, 896), torch.empty(896, 8), torch.empty(8, 896), torch.empty(128, 8)]
    return out


def main():
    ps = shapes()
    res = {}
    for t in TASKS:
        res[t] = {}
        for kind in ("c", "vartheta", "sqrt", "fisher"):
            rows = []
            for s in SEEDS:
                st = torch.load(ROOT / f"results/ckpt/t2_d_{t}_s{s}.pt", map_location="cpu")
                assert sum(p.numel() for p in ps) == st["theta"].numel()
                w = importance(kind, st, ps, s)
                rows.append([float(w.std() / w.mean()), float(torch.quantile(w[::7], 0.05)), float(torch.quantile(w[::7], 0.95))])
            m = np.mean(rows, 0)
            res[t][kind] = dict(cv=float(m[0]), p05=float(m[1]), p95=float(m[2]))
    out = ROOT / "results/diag"
    out.mkdir(parents=True, exist_ok=True)
    (out / "importance_spread.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
