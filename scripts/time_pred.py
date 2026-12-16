"""Temps de prédiction MAP et linéarisé par exemple (OBQA val-cal), sur la solution D de terrain 2 (graine 0). Écrit results/timing/predict_time.json."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import predict as P  # noqa: E402
from src.data import val_halves  # noqa: E402
from src.model import LoraLM, DEVICE, assign_flat, predict_logits  # noqa: E402

REPEATS = 3


def timed(f):
    out = []
    for _ in range(REPEATS):
        t0 = time.time()
        f()
        if DEVICE.type == "mps":
            torch.mps.synchronize()
        out.append(time.time() - t0)
    return float(np.median(out))


def main():
    model = LoraLM(base_dtype=torch.float32, seed=0)
    st = torch.load(ROOT / "results/ckpt/t2_d_obqa_s0.pt", map_location="cpu")
    assign_flat(model.lora_params(), st["theta"].to(DEVICE))
    sigma = (1.0 / (st["c"] - st["vt"]).clamp_min(1e-12)).to(DEVICE)
    cal, _ = val_halves("obqa")
    predict_logits(model, cal)  # chauffe
    t_map = timed(lambda: predict_logits(model, cal))
    t_lin = timed(lambda: P.lin_collect(model, cal, sigma))
    res = dict(n_examples=len(cal), repeats=REPEATS, map_s_per_example=t_map / len(cal), lin_s_per_example=t_lin / len(cal))
    out = ROOT / "results/timing"
    out.mkdir(parents=True, exist_ok=True)
    (out / "predict_time.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
