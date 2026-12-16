"""Fusion de LoRA (terrain 2) : un LoRA par tâche depuis la même base, fusions pondérées par coordonnée, évaluées sur toutes les tâches."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import torch  # noqa: E402

from src.merge import importance, weighted_merge, ties_merge  # noqa: E402
from src.model import LoraLM, assign_flat  # noqa: E402
from src.runner import eval_tasks, CKPT  # noqa: E402

TASKS = ["obqa", "boolq", "winogrande_s"]
VARIANTS = {
    "adamw": ["uniform", "fisher", "ties"],
    "d": ["uniform", "c", "vartheta", "sqrt", "shuffle", "ties"],
}


def main(seeds, prefix="t2", outdir="results/terrain2"):
    out_dir = ROOT / outdir
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        out = out_dir / f"fusion_s{seed}.json"
        if out.exists():
            continue
        model = LoraLM(base_dtype=torch.float32, seed=seed)
        ps = model.lora_params()
        res = {}
        for method, variants in VARIANTS.items():
            sts = [torch.load(CKPT / f"{prefix}_{method}_{t}_s{seed}.pt", map_location="cpu") for t in TASKS]
            thetas = [s["theta"] for s in sts]
            theta0 = sts[0]["theta0"]
            res[f"{method}:individuel"] = {t: eval_tasks(_set(model, ps, th), [t])[t] for t, th in zip(TASKS, thetas)}
            for v in variants:
                if v == "ties":
                    merged = ties_merge(thetas, theta0)
                else:
                    ws = [importance(v, s, ps, seed) for s in sts]
                    merged = weighted_merge(thetas, ws)
                res[f"{method}:{v}"] = eval_tasks(_set(model, ps, merged), TASKS)
        res["base"] = eval_tasks(_set(model, ps, theta0), TASKS)
        out.write_text(json.dumps(res, indent=1, default=float))
        print("écrit", out, flush=True)


def _set(model, ps, theta):
    assign_flat(ps, theta.to(ps[0].device))
    return model


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
