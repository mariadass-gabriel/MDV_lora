"""Sensibilité de D à κ et lr sur val-éval OBQA (MAP + T), à partir des poids sauvegardés de la grille.
T est celle réglée sur val-cal pendant la grille ; la NLL de val-cal est recalculée pour vérifier que les poids sont les bons.
Écrit results/sensitivity/val_eval.json."""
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

from src import predict as P  # noqa: E402
from src.data import val_halves  # noqa: E402
from src.model import LoraLM, DEVICE, assign_flat, predict_logits  # noqa: E402

KAPPAS, LRS, H0, SEEDS = [0.1, 0.3, 1.0, 3.0], [0.003, 0.01, 0.03, 0.06], 3e-4, [0, 1, 2]


def main():
    model = LoraLM(base_dtype=torch.float32, seed=0)
    cal, ev = val_halves("obqa")
    res = {}
    for k in KAPPAS:
        for lr in LRS:
            for s in SEEDS:
                name = f"g_d_k{k:g}_lr{lr:g}_h{H0:g}_s{s}"
                r = json.loads((ROOT / f"results/grid/{name}.json").read_text())
                if r["status"] != "ok":
                    res[name] = None
                    continue
                st = torch.load(ROOT / f"results/ckpt/{name}.pt", map_location="cpu")
                assign_flat(model.lora_params(), st["theta"].to(DEVICE))
                T = r["eval"]["T_map"]
                nll = lambda ex: P.nll(P.sample_probs(predict_logits(model, ex), None, ex.K, 0.0, T), ex.labels)
                res[name] = dict(val_eval_nll=nll(ev), val_cal_nll=nll(cal), val_cal_nll_grid=r["eval"]["cal_nll_T"])
    gap = max(abs(v["val_cal_nll"] - v["val_cal_nll_grid"]) for v in res.values() if v)
    out = ROOT / "results/sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    (out / "val_eval.json").write_text(json.dumps(res, indent=1))
    print(f"{len(res)} points ; écart maximal avec la NLL de val-cal de la grille : {gap:.2e}")


if __name__ == "__main__":
    main()
